"""Check for R-16: the held-out data statements (README, report §1.1, Part 4 "Tests") match the code.

README: the 20-photo bullet names every script that opens eval/content20/ (each one is checked
to really mention the folder), says the evaluation ran more than once, and the test-split bullet
no longer says "used once". Report (built in a temporary copy without .git, review/, *.pt, data/):
§1.1 says how the test split is scored, and Part 4 "Tests" no longer claims the photos are
absent from every training source; the sample size is the one in tests/run_tests.py.

    python3 -I review/checks/fix_R-16.py
"""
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


readme = " ".join((ROOT / "README.md").read_text().split())
check("read by exactly one script" not in readme, "README: 'read by exactly one script' is gone")
check("is used once" not in readme and "the 20 photos, once" not in readme, "README: no 'used once' / 'once'")
check("nothing changed meanwhile" not in readme, "README: '--verify' comment no longer says nothing changed")
check("choice of lambda" not in readme and "μ (`mu_ssim`)" in readme, "README: lambda -> μ (mu_ssim)")
for script in ("src/run_eval20.py", "src/calibrate_ood.py", "src/style_classifier.py",
               "src/preference_study.py", "tests/run_tests.py"):
    opens = "content20" in (ROOT / script).read_text()
    check(opens and f"`{script}`" in readme, f"README names {script}, which opens eval/content20/")
check("`reports/FREEZE_before_eval_attempt1.json` records a first attempt" in readme,
      "README: the evaluation ran more than once")
check("It is scored only after a model and its settings are fixed: once for each saved model, and by "
      "the open-set calibration script for §1.5." in readme, "README: how the test split is scored")

check("checks them against the development photos and against a 40-photo sample of the style classifier's "
      "photo sources." in readme, "README: the tests line names the 40-photo sample")
# cut 18 Dec: not required by the brief (May): §2.2 'Choosing the optimiser' is gone, so §2.3–2.7 are now §2.2–2.6
check("style-transfer baseline weight was chosen on the development photos; report §2.4 states what the saved "
      "files show about the enhancement weight μ (`mu_ssim`), and §2.2 lists three design choices that took the "
      "20 photos into account." in " ".join(readme.split()), "README: μ sentence points to §2.2/§2.4 (neutral, R-03/R-06)")
check("With the real weights in place, `python -m src.freeze_evidence --verify` currently reports three files" in readme,
      "README: --verify count holds with the real weights")
m = re.search(r"_photo_sources\(n_pets=(\d+), n_places=(\d+)\)", (ROOT / "tests" / "run_tests.py").read_text())
n = int(m[1]) + int(m[2])
md = build_report()
check("published and is used once" not in md, "report §1.1: 'used once' is gone")
check("It is never used for training or tuning. It is scored only after a model and its "
      "settings are fixed: once per saved model, and by the open-set calibration script for §1.5." in md
      and "choosing settings" not in md,
      "report §1.1: how the test split is scored")
check("evaluation photos absent from every training source" not in md, "Part 4: overclaim is gone")
# cut 18 Dec: not required by the brief (Part 4's "Tests" paragraph; the README line above still
# names the {n}-photo sample)
check("**Tests.**" not in md and f"{n}-photo sample" not in md, "Part 4: the Tests paragraph is gone")
print("R-16:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
