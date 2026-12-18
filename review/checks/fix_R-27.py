"""Check for R-27: §2.6 says the photos are our own and everyone shown consented (H9, May, 18 December).

Builds the report in a temporary copy and checks that §2.6 opens with
"The <n> photos are our own, used with the consent of everyone shown.", with <n> read from
eval/content20_manifest.json. Prints no result from §2.6.

    <course python> -I review/checks/fix_R-27.py
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

n = len(json.loads((ROOT / "eval" / "content20_manifest.json").read_text()))
want = f"The {n} photos are our own, used with the consent of everyone shown."
with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    check(run.returncode == 0, "build_report runs")
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    # cut 18 Dec: not required by the brief (May): §2.2 'Choosing the optimiser' is gone, so §2.3–2.7 are now §2.2–2.6
    start = md.find("### 2.5 ")
    sec = md[start:md.find("### 2.6", start)] if start >= 0 else ""
    first_para = sec.split("\n\n")[1].strip() if sec.count("\n\n") >= 1 else ""
    check(first_para == want, "§2.5 opens with the consent sentence")
    check(md.count("used with the consent of everyone shown") == 1, "the sentence appears once")
sys.exit(0 if ok else 1)
